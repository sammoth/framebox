// App-wide preferences (the Settings window) and the window itself.

import GIMM
import SwiftUI

enum AppPreferences {
    static let memoryLimitKey = "gpuMemoryLimitGB"
    static let ffmpegPathKey = "ffmpegPath", ffprobePathKey = "ffprobePath"   // empty = automatic
    static let outputFolderKey = "defaultOutputFolder"   // empty = next to the source

    /// Where "Default" output goes: the folder chosen in Settings, or the source's folder if none is set
    /// (or it no longer exists).
    static func defaultOutputFolder(for source: URL) -> URL {
        if let p = configuredOutputFolder { return URL(fileURLWithPath: p, isDirectory: true) }
        return source.deletingLastPathComponent()
    }

    /// The folder set in Settings, if it still exists.
    static var configuredOutputFolder: String? {
        guard let p = UserDefaults.standard.string(forKey: outputFolderKey), !p.isEmpty else { return nil }
        var isDir: ObjCBool = false
        return FileManager.default.fileExists(atPath: p, isDirectory: &isDir) && isDir.boolValue ? p : nil
    }

    /// Hands the configured ffmpeg/ffprobe (if any) to the video pipeline.
    static func applyFFmpegPaths() {
        FFTools.configure(ffmpeg: UserDefaults.standard.string(forKey: ffmpegPathKey),
                          ffprobe: UserDefaults.standard.string(forKey: ffprobePathKey))
    }

    /// GPU memory a render may use (bytes); unset = MotionMemory's default (80% of the recommended working set).
    static var memoryLimitBytes: Double {
        let gb = UserDefaults.standard.double(forKey: memoryLimitKey)
        return gb > 0 ? gb * 1e9 : MotionMemory.defaultLimitBytes
    }

    static var defaultLimitGB: Double { (MotionMemory.defaultLimitBytes / 1e9).rounded() }
}

struct PreferencesView: View {
    @AppStorage(AppPreferences.memoryLimitKey) private var limitGB = 0.0   // 0 = default
    @AppStorage(AppPreferences.ffmpegPathKey) private var ffmpegPath = ""
    @AppStorage(AppPreferences.ffprobePathKey) private var ffprobePath = ""
    @State private var ffStatus: FFTools.Status?
    @AppStorage(AppPreferences.outputFolderKey) private var outputFolder = ""
    @State private var folderMode = 0   // 0 source folder, 1 a chosen folder

    private var ramGB: Double { (MotionMemory.physicalMemoryBytes / 1e9).rounded() }
    private var recommendedGB: Double { (MotionMemory.recommendedWorkingSetBytes / 1e9).rounded() }
    private var effective: Double { limitGB > 0 ? limitGB : AppPreferences.defaultLimitGB }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            SectionHeader(title: "Default output location")
            Picker("", selection: Binding(get: { folderMode }, set: { m in
                if m == 1, outputFolder.isEmpty {
                    if let f = chooseFolder() { outputFolder = f; folderMode = 1 }
                } else {
                    folderMode = m
                    if m == 0 { outputFolder = "" }
                }
            })) {
                Text("Source folder").tag(0)
                Text("Folder").tag(1)
            }
            .pickerStyle(.segmented).labelsHidden()
            .onAppear { folderMode = outputFolder.isEmpty ? 0 : 1 }
            if folderMode == 1 {
                HStack(spacing: 8) {
                    Text(outputFolder.isEmpty ? "No folder chosen" : (outputFolder as NSString).abbreviatingWithTildeInPath)
                        .font(.caption.monospaced()).lineLimit(1).truncationMode(.middle)
                        .foregroundStyle(AppPreferences.configuredOutputFolder == nil ? Color.yellow : .primary)
                        .help(outputFolder)
                    Spacer()
                    Button("Choose…") { if let f = chooseFolder() { outputFolder = f } }.buttonStyle(MonochromeButtonStyle())
                }
            }
            Text(folderMode == 0
                 ? "Rendered videos go next to their source. Each video's Output section can still choose Source, this Default, or a Custom file."
                 : (AppPreferences.configuredOutputFolder == nil && !outputFolder.isEmpty
                    ? "That folder no longer exists: renders set to Default go next to their source until another is chosen."
                    : "Rendered videos go in this folder. Each video's Output section can still choose Source, this Default, or a Custom file."))
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)

            Divider().padding(.vertical, 4)

            SectionHeader(title: "GPU memory limit")
            HStack(spacing: 10) {
                MonoSlider(value: Binding(get: { effective }, set: { limitGB = $0.rounded() }),
                           range: 4 ... max(ramGB, 8), resetValue: AppPreferences.defaultLimitGB, step: 1)
                Text(String(format: "%.0f GB", effective)).font(.body.monospacedDigit()).frame(width: 56, alignment: .trailing)
            }
            Text("""
                The most GPU memory a render or preview frame may use. If a frame needs more, rendering stops \
                with a message instead of running the Mac into swap. Auto motion resolution picks the largest \
                that is estimated to fit, and settings estimated to need more are marked in orange.
                """)
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Text(String(format: "This Mac: %.0f GB of memory, of which macOS recommends at most %.0f GB for the GPU. Default limit: %.0f GB (80%% of that).",
                        ramGB, recommendedGB, AppPreferences.defaultLimitGB))
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack {
                Spacer()
                Button("Use Default") { limitGB = 0 }
                    .buttonStyle(MonochromeButtonStyle())
                    .disabled(limitGB == 0)
            }

            Divider().padding(.vertical, 4)

            SectionHeader(title: "ffmpeg")
            Text("Framebox uses ffmpeg to read video and audio, and ffprobe to read their details. Leave these empty to find them automatically (Homebrew, MacPorts, PATH; an ffmpeg with Rubber Band preferred). An ffmpeg on its own uses the ffprobe next to it.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            toolRow("ffmpeg", $ffmpegPath)
            toolRow("ffprobe", $ffprobePath)
            ffStatusView
        }
        .task(id: ffmpegPath + "\u{0}" + ffprobePath) {
            try? await Task.sleep(for: .milliseconds(300))   // settle while typing
            AppPreferences.applyFFmpegPaths()
            ffStatus = nil
            ffStatus = await Task.detached(priority: .userInitiated) { FFTools.status() }.value
            if ffStatus?.problem == nil {
                for item in AppModel.shared.items { item.retryLoadIfFailed() }
            }
        }
        .padding(20)
        .frame(width: 480)
        .background(Color.black)
        .preferredColorScheme(.dark)
    }

    private func toolRow(_ name: String, _ path: Binding<String>) -> some View {
        HStack(spacing: 8) {
            Text(name).font(.caption).frame(width: 48, alignment: .leading)
            TextField("Automatic", text: path)
                .textFieldStyle(.roundedBorder).font(.caption.monospaced())
            Button("Choose…") { choose(name, into: path) }.buttonStyle(MonochromeButtonStyle())
            Button { path.wrappedValue = "" } label: { Image(systemName: "xmark") }
                .buttonStyle(MonochromeButtonStyle())
                .disabled(path.wrappedValue.isEmpty)
                .help("Find \(name) automatically")
        }
    }

    @ViewBuilder private var ffStatusView: some View {
        if let s = ffStatus {
            if let problem = s.problem {
                Label(problem, systemImage: "exclamationmark.triangle.fill")
                    .font(.caption).foregroundStyle(.yellow).fixedSize(horizontal: false, vertical: true)
            } else {
                VStack(alignment: .leading, spacing: 3) {
                    Label((s.version ?? "ffmpeg") + (s.hasRubberband ? " · Rubber Band ✓" : " · no Rubber Band (audio stretching uses atempo)"),
                          systemImage: "checkmark.circle.fill")
                        .foregroundStyle(Color.frameboxViolet)
                        .lineLimit(2)
                    Text("ffmpeg: \(s.ffmpeg ?? "-")\nffprobe: \(s.ffprobe ?? "-")")
                        .font(.caption2.monospaced()).foregroundStyle(.secondary).textSelection(.enabled)
                }
                .font(.caption)
            }
        } else {
            HStack(spacing: 6) { ProgressView().controlSize(.mini); Text("Checking…") }.font(.caption).foregroundStyle(.secondary)
        }
    }

    private func choose(_ name: String, into path: Binding<String>) {
        let panel = NSOpenPanel()
        panel.message = "Choose the \(name) executable"
        panel.canChooseFiles = true; panel.canChooseDirectories = false; panel.allowsMultipleSelection = false
        panel.showsHiddenFiles = true            // /opt and /usr/local are hidden in Finder
        panel.treatsFilePackagesAsDirectories = true
        let start = ["/opt/homebrew/bin", "/usr/local/bin"].first { FileManager.default.fileExists(atPath: $0) } ?? "/"
        panel.directoryURL = URL(fileURLWithPath: path.wrappedValue.isEmpty ? start : (path.wrappedValue as NSString).deletingLastPathComponent)
        if panel.runModal() == .OK, let url = panel.url { path.wrappedValue = url.path }
    }

    private func chooseFolder() -> String? {
        let panel = NSOpenPanel()
        panel.message = "Choose the default folder for rendered videos"
        panel.canChooseFiles = false; panel.canChooseDirectories = true; panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        if !outputFolder.isEmpty { panel.directoryURL = URL(fileURLWithPath: outputFolder) }
        return panel.runModal() == .OK ? panel.url?.path : nil
    }
}
