// Right-hand pane: source info and the selected video's output settings, render controls and status.

import AppKit
import GIMM
import SwiftUI

struct SettingsPane: View {
    @AppStorage(AppPreferences.memoryLimitKey) private var limitGB = 0.0   // re-evaluates warnings when the limit changes
    @AppStorage(AppPreferences.outputFolderKey) private var outputFolderPref = ""   // re-evaluates the output path
    let model: AppModel
    @Bindable var item: VideoItem
    @AppStorage("showAdvancedSettings") private var showAdvanced = false   // remembered

    private var locked: Bool { item.renderState.isActive }

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    source
                    Group {
                        frameRate
                        slowdown
                        result
                        audio
                        enhance
                        advanced
                        output
                    }
                    .disabled(locked)
                }
                // Never let a control wider than the column widen the pane. Segmented pickers are
                // rigid and AppKit sizes a disabled one wider (equal segments), so locking the
                // settings for a render would push the pane past its frame and over the divider.
                .frame(minWidth: 0, maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 16)
                .padding(.top, 34)
                .padding(.bottom, 16)
            }
            .scrollIndicators(.never)
            renderControls
                .padding(16)
                .background(Color.black)
                .overlay(alignment: .top) { Rectangle().fill(Color.white.opacity(0.1)).frame(height: 1) }
        }
        .background(Color.black)
        .onReceive(NotificationCenter.default.publisher(for: .init("FrameboxShowAdvanced"))) { _ in showAdvanced = true }
    }

    // MARK: sections

    private var source: some View {
        VStack(alignment: .leading, spacing: 6) {
            SectionHeader(title: "Source")
            if let i = item.info {
                Group {
                row("Size", "\(i.width) × \(i.height)" + (i.sampleAspect != (1, 1) ? "  (SAR \(i.sampleAspect.0):\(i.sampleAspect.1))" : ""))
                HStack(spacing: 6) {
                    rowLabel("Frame rate")
                    Text("\(OutputSettings.number(i.frameRate)) fps").monospacedDigit()
                    if i.isVFR {
                        Text("VFR").font(.caption2.weight(.bold)).padding(.horizontal, 4).padding(.vertical, 1)
                            .overlay { RoundedRectangle(cornerRadius: 3).strokeBorder(Color.white.opacity(0.5)) }
                            .help("Variable frame rate: frame timing is taken from each frame's timestamp")
                    }
                }
                row("Duration", "\(formatDuration(i.lastFrameTime)) · \(i.frameCount) frames")
                row("Format", "\(i.pixelFormat) · \(i.bitsPerComponent)-bit")
                row("Colour", "\(i.matrix.rawValue.uppercased()) \(i.fullRange ? "full" : "limited")"
                    + (i.colorTransfer.map { " · \($0)" } ?? ""))
                row("Audio", i.audioCodec ?? "none")
                }
                .font(.caption)
            } else if let e = item.loadError {
                Text(e).font(.caption).foregroundStyle(.red)
            } else {
                ProgressView().controlSize(.small)
            }
        }
    }

    private var frameRate: some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionHeader(title: "Frame rate")
            Picker("", selection: $item.settings.rateMode) {
                ForEach(OutputSettings.RateMode.allCases) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            if item.settings.rateMode == .multiple {
                HStack(spacing: 8) {
                    Text("×").foregroundStyle(.secondary)
                    Stepper(value: $item.settings.multiple, in: 2 ... 16) {
                        Text("\(item.settings.multiple)").font(.body.monospacedDigit().weight(.medium))
                    }
                    Spacer()
                }
                Text(item.settings.multiple == 2 ? "1 new frame between each pair of source frames"
                     : "\(item.settings.multiple - 1) new frames between each pair of source frames")
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                HStack(spacing: 6) {
                    NumberField(placeholder: "fps", value: $item.settings.fixedFPS, width: 60)
                    Text("fps").foregroundStyle(.secondary)
                    Spacer()
                    Menu("Presets") {
                        ForEach([23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60, 90, 120, 240], id: \.self) { r in
                            Button(OutputSettings.number(r)) { item.settings.fixedFPS = r }
                        }
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                }
                Text("Output frames at exactly this rate, each placed in time between its source frames")
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var slowdown: some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionHeader(title: "Slowdown")
            HStack(spacing: 8) {
                MonoSlider(value: $item.settings.slowdown, range: 1 ... 8, resetValue: 1, step: 0.05)
                NumberField(placeholder: "×", value: Binding(get: { item.settings.slowdown },
                                                             set: { item.settings.slowdown = min(max($0, 1), 100) }),
                            format: .number.precision(.fractionLength(0 ... 2)), width: 44)
                Text("×").foregroundStyle(.secondary)
            }
            HStack(spacing: 6) {
                ForEach([1, 1.5, 2, 2.5, 4], id: \.self) { s in
                    Button(OutputSettings.number(s) + "×") { item.settings.slowdown = s }
                        .buttonStyle(MonochromeButtonStyle(prominent: abs(item.settings.slowdown - s) < 0.001))
                        .font(.caption)
                        .focusable(false)
                }
            }
        }
    }

    private var result: some View {
        VStack(alignment: .leading, spacing: 4) {
            SectionHeader(title: "Result")
            if let sched = item.schedule {
                let c = sched.counts
                Text("\(sched.outputIsVFR ? "≈ " : "")\(OutputSettings.number(sched.outputFrameRate)) fps\(sched.outputIsVFR ? " avg" : "") · \(formatDuration(sched.outputDuration))")
                    .font(.title3.monospacedDigit().weight(.medium))
                Text("\(c.total) frames, \(c.interpolated) of them new (\(c.total > 0 ? 100 * c.interpolated / c.total : 0)%)")
                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                if item.info?.isVFR == true, item.settings.rateMode == .multiple {
                    Text("Variable frame rate: the source's timing is kept")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
        }
    }

    private var audio: some View {
        VStack(alignment: .leading, spacing: 6) {
            SectionHeader(title: "Audio")
            if item.info?.audioCodec == nil {
                Text("No audio in the source").font(.caption).foregroundStyle(.secondary)
            } else {
                Toggle("Include audio", isOn: $item.settings.includeAudio)
                    .toggleStyle(.checkbox)
                if item.settings.includeAudio {
                    Text(item.settings.slowdown > 1.0001
                         ? (FFTools.hasRubberband ? "Stretched \(OutputSettings.number(item.settings.slowdown))×, pitch preserved (Rubber Band)"
                            : "Stretched \(OutputSettings.number(item.settings.slowdown))× with atempo. Install Homebrew's ffmpeg-full for Rubber Band quality")
                         : "Copied unchanged")
                        .font(.caption).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    private var advanced: some View {
        VStack(alignment: .leading, spacing: 10) {
            Button {
                withAnimation(.easeOut(duration: 0.15)) { showAdvanced.toggle() }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "chevron.right").rotationEffect(.degrees(showAdvanced ? 90 : 0))
                        .font(.caption2.weight(.semibold))
                    SectionHeader(title: "Advanced")
                }
            }
            .buttonStyle(.plain)
            .focusable(false)

            if showAdvanced {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Model").font(.caption)
                    Picker("", selection: $item.settings.model) {
                        ForEach(InterpolationModel.allCases) { Text($0.rawValue).tag($0) }
                    }
                    .pickerStyle(.segmented).labelsHidden()
                    Text(modelHelp).font(.caption2).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
                VStack(alignment: .leading, spacing: 4) {
                    Text("Motion resolution").font(.caption)
                    Picker("", selection: motionModeBinding) {
                        ForEach(OutputSettings.MotionMode.allCases) { Text($0.rawValue).tag($0) }
                    }
                    .pickerStyle(.segmented).labelsHidden()
                    if item.settings.motionMode == .custom {
                        HStack(spacing: 8) {
                            MonoSlider(value: customShortSideBinding, range: customRange, resetValue: customReset, step: 10)
                            Text("\(item.settings.motionShortSide)p").font(.caption.monospacedDigit()).frame(width: 46, alignment: .trailing)
                        }
                    }
                    Text(motionHelp).font(.caption2).foregroundStyle(motionFits ? .secondary : Color.orange)
                        .fixedSize(horizontal: false, vertical: true)
                }
                VStack(alignment: .leading, spacing: 4) {
                    Text("Scene cut detection").font(.caption)
                    Picker("", selection: $item.settings.sceneCuts) {
                        ForEach(OutputSettings.SceneCuts.allCases) { Text($0.rawValue).tag($0) }
                    }
                    .pickerStyle(.segmented).labelsHidden()
                    Text("Across a detected cut, frames are held instead of blending two shots")
                        .font(.caption2).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    // MARK: enhance

    private var sourceSize: PixelSize? { item.info.map { PixelSize(width: $0.width, height: $0.height) } }
    private var maxInputScale: Double {
        sourceSize.map { OutputSettings.maxInputScale(width: $0.width, height: $0.height) } ?? 1
    }
    /// Smallest input: about 64 px on the short side.
    private var minInputScale: Double {
        sourceSize.map { min(maxInputScale, 64 / Double(max(min($0.width, $0.height), 1))) } ?? 0.1
    }
    private var inputScale: Double { min(item.settings.inputScale ?? maxInputScale, maxInputScale) }
    private var outputRange: ClosedRange<Double> { min(0.25, 4 * inputScale) ... 4 * inputScale }

    @ViewBuilder private var enhance: some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionHeader(title: "Enhance")
            if !Enhance.isAvailable {
                Text("Denoising and upscaling use Apple's VideoToolbox processors and aren't supported on this Mac.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            } else {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Denoise").font(.caption)
                        Spacer()
                        Text(item.settings.denoise > 0 ? String(format: "%.2f", item.settings.denoise) : "Off")
                            .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    }
                    MonoSlider(value: $item.settings.denoise, range: 0 ... 1, resetValue: 0, step: 0.05)
                }
                Toggle("Upscale (Apple 4×)", isOn: $item.settings.upscale)
                    .toggleStyle(.switch).controlSize(.mini).font(.caption)
                if item.settings.upscale, let src = sourceSize {
                    let inSize = Enhance.even(Double(src.width) * inputScale, Double(src.height) * inputScale)
                    let outSize = Enhance.even(Double(src.width) * item.settings.outputScale, Double(src.height) * item.settings.outputScale)
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("Input").font(.caption)
                            Spacer()
                            Text("\(inSize.description) · \(Int((inputScale * 100).rounded()))%")
                                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        MonoSlider(value: Binding(get: { inputScale }, set: { v in
                                       item.settings.inputScale = v >= maxInputScale - 0.0005 ? nil : v
                                       // keep the output within what the 4x upscale makes
                                       item.settings.outputScale = min(item.settings.outputScale, 4 * (item.settings.inputScale ?? maxInputScale))
                                   }),
                                   range: minInputScale ... max(maxInputScale, minInputScale + 0.001), resetValue: maxInputScale, step: 0.01)
                        HStack {
                            Text("Output").font(.caption)
                            Spacer()
                            Text("\(outSize.description) · \(OutputSettings.number(item.settings.outputScale))× source")
                                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        MonoSlider(value: $item.settings.outputScale, range: outputRange, resetValue: min(1, outputRange.upperBound), step: 0.05)
                    }
                }
            }
        }
    }

    private var modelHelp: String {
        switch item.settings.model {
        case .flowFormer: "Motion from FlowFormer: keeps the most fine detail (hair strands, texture); very fast motion can break up a little."
        case .raft: "Motion from RAFT: smoother, more coherent fast motion with slightly softer detail, and faster to render."
        }
    }

    private var memoryLimit: Double { _ = limitGB; return AppPreferences.memoryLimitBytes }

    /// Apple denoise/upscale on: its memory counts against the limit too.
    private var enhanced: Bool { item.info.map { item.settings.enhance(width: $0.width, height: $0.height).isActive } ?? false }

    private var videoShortSide: Int? { item.processingSize.map { min($0.width, $0.height) } }

    /// Short side Auto resolves to for this video, model and memory limit.
    private var autoShortSide: Int? {
        item.processingSize.map { i in
            let ds = RenderOptions.autoDS(width: i.width, height: i.height, variant: item.settings.model.variant, limit: memoryLimit, enhanced: enhanced)
            return Int((Double(min(i.width, i.height)) * ds).rounded())
        }
    }

    /// Switching to Custom starts the slider where Auto was, so nothing changes until it moves.
    private var motionModeBinding: Binding<OutputSettings.MotionMode> {
        Binding(get: { item.settings.motionMode }, set: { mode in
            if mode == .custom, item.settings.motionMode == .auto, let a = autoShortSide {
                item.settings.motionShortSide = min(max((a + 5) / 10 * 10, Int(customRange.lowerBound)), Int(customRange.upperBound))
            }
            item.settings.motionMode = mode
        })
    }

    /// 120p up to the video's own short side.
    private var customRange: ClosedRange<Double> {
        let hi = Double(min(videoShortSide ?? OutputSettings.customShortSides.upperBound, OutputSettings.customShortSides.upperBound))
        return min(Double(OutputSettings.customShortSides.lowerBound), hi) ... max(hi, Double(OutputSettings.customShortSides.lowerBound))
    }
    private var customReset: Double { min(max(540, customRange.lowerBound), customRange.upperBound) }

    private var customShortSideBinding: Binding<Double> {
        Binding(get: { Double(item.settings.motionShortSide) },
                set: { item.settings.motionShortSide = Int(($0 / 10).rounded()) * 10 })
    }

    /// Whether the chosen motion resolution is estimated to fit the memory limit (Auto always does). One
    /// that doesn't can still be used: a frame that goes over stops the render.
    private var motionFits: Bool {
        guard let i = item.processingSize, let ds = item.settings.motionDS(width: i.width, height: i.height) else { return true }
        return MotionMemory.fits(width: i.width, height: i.height, ds: ds, variant: item.settings.model.variant, limit: memoryLimit, enhanced: enhanced)
    }

    private var motionHelp: String {
        let variant = item.settings.model.variant
        let auto = item.processingSize.map { RenderOptions.autoDS(width: $0.width, height: $0.height, variant: variant, limit: memoryLimit, enhanced: enhanced) } ?? 1
        let ds = item.processingSize.flatMap { item.settings.motionDS(width: $0.width, height: $0.height) } ?? auto
        if let i = item.processingSize, !motionFits {
            let need = MotionMemory.estimatedPeakBytes(width: i.width, height: i.height, ds: ds, variant: variant, enhanced: enhanced)
            return String(format: "Probably too large for this video with %@: estimated to need about %.0f GB of GPU memory, over the %.0f GB limit (Settings). If the first frame goes over, the render stops.",
                          item.settings.model.rawValue, need / 1e9, memoryLimit / 1e9)
        }
        let px = item.processingSize.map { i -> String in
            let m = GIMMInterpolator.motionSize(height: i.height, width: i.width, dsFactor: ds)
            return "\(m.width)×\(m.height)"
        } ?? ""
        let what: String
        switch item.settings.motionMode {
        case .auto: what = "Auto: about 540p (by the short side), less if the video is smaller or the GPU memory limit (Settings) needs it."
        case .custom: what = "Lower copes better with very large movements and is faster; higher follows fine motion."
        case .full: what = "The video's own size: follows the finest motion, slowest, and copes worst with large movements."
        }
        return "Motion is estimated at \(px). \(what)"
    }

    private var output: some View {
        VStack(alignment: .leading, spacing: 6) {
            SectionHeader(title: "Output")
            // while rendering, show where that render goes (fixed at its start), not the plan for the next one
            let shown = (locked ? item.activeOutput : nil) ?? item.plannedOutputURL
            Picker("", selection: Binding(get: { item.settings.outputLocation }, set: { loc in
                // Custom needs a file: choosing it without one opens the save panel (cancel keeps the old choice)
                if loc == .custom, item.settings.customOutput == nil { chooseOutput() } else { item.settings.outputLocation = loc }
            })) {
                ForEach(OutputSettings.OutputLocation.allCases) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented).labelsHidden()
            .help("Source: next to the video. Default: the location set in Settings. Custom: a file chosen with Choose…")
            VStack(alignment: .leading, spacing: 1) {
                if locked, item.activeOutput != nil {
                    Text("Rendering to").font(.caption2).foregroundStyle(.secondary)
                }
                Text(shown.lastPathComponent)
                    .font(.caption)
                    .lineLimit(2)
                    .truncationMode(.middle)
                Text("in " + (shown.deletingLastPathComponent().path as NSString).abbreviatingWithTildeInPath)
                    .font(.caption2).foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            .help(shown.path)
            HStack(spacing: 6) {
                Button("Choose…") { chooseOutput() }
                Spacer()
                if let out = item.outputURL {
                    Button("Reveal", systemImage: "magnifyingglass") { NSWorkspace.shared.activateFileViewerSelecting([out]) }
                }
            }
            .buttonStyle(MonochromeButtonStyle())
            .font(.caption)
            .focusable(false)
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("Quality").font(.caption)
                    Spacer()
                    Text(String(format: "%.2f", item.settings.quality)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }
                MonoSlider(value: $item.settings.quality, range: 0.5 ... 1, resetValue: 0.83, step: 0.01)
                Text("HEVC 10-bit (VideoToolbox)").font(.caption2).foregroundStyle(.secondary)
            }
            .padding(.top, 6)
            VStack(alignment: .leading, spacing: 4) {
                Text("Container").font(.caption)
                Picker("", selection: $item.settings.container) {
                    ForEach(OutputSettings.Container.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented).labelsHidden()
            }
        }
    }

    // MARK: render

    @ViewBuilder private var renderControls: some View {
        VStack(alignment: .leading, spacing: 10) {
            if item.renderState.isActive, let stage = item.renderStage {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    ProgressView().controlSize(.mini)
                    Text(stage).fixedSize(horizontal: false, vertical: true)
                }
                .font(.caption)
            }
            switch item.renderState {
            case .rendering(let s):
                ProgressView(value: s.fraction).tint(.frameboxViolet)
                HStack {
                    Text("Frame \(s.frame) of \(s.total)")
                    Spacer()
                    Text(String(format: "%.2f fps", s.fps))
                }
                .font(.caption.monospacedDigit())
                HStack {
                    Text("Elapsed \(formatClock(s.elapsed))")
                    Spacer()
                    Text("Left ~\(formatClock(s.eta))")
                }
                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 4) {
                        Image(systemName: "memorychip")
                        Text("Memory \(formatBytes(Double(s.process)))")
                    }
                    Text("model \(formatBytes(Double(s.gpuActive))) · cache \(formatBytes(Double(s.gpuCache))) · peak \(formatBytes(Double(s.gpuPeak)))")
                        .padding(.leading, 18)
                }
                .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                .help("Framebox's total memory. Model: GPU memory in use now. GPU cache: freed buffers MLX keeps for reuse (capped at a quarter of RAM; it speeds rendering up). Peak: most GPU memory in use at once during this render.")
            case .queued:
                if let position = model.queuePosition(of: item) {
                    Label(position == 1 ? "Queued: next, after the current render" : "Queued: \(ordinal(position)) in line",
                          systemImage: "clock").font(.caption).foregroundStyle(.secondary)
                }
            case .finished(_, let frames, let interpolated, let seconds, let peakMemory, let peakGPU):
                VStack(alignment: .leading, spacing: 3) {
                    Label("Rendered \(frames) frames (\(interpolated) new) in \(formatClock(seconds))", systemImage: "checkmark.circle.fill")
                        .foregroundStyle(Color.frameboxViolet)
                    HStack(spacing: 4) {
                        Image(systemName: "memorychip")
                        Text("Peak memory \(formatBytes(Double(peakMemory))) · GPU peak \(formatBytes(Double(peakGPU)))")
                    }
                    .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                    .help("Highest total memory Framebox used during the render, and the most GPU memory the model had in use at once")
                }
                .font(.caption)
            case .cancelled:
                Label("Cancelled: the part rendered so far was saved", systemImage: "xmark.circle")
                    .font(.caption).foregroundStyle(.secondary)
            case .failed(let msg):
                Label(msg, systemImage: "exclamationmark.triangle.fill").font(.caption).foregroundStyle(.yellow)
                    .lineLimit(4)
            case .idle:
                EmptyView()
            }

            if locked {
                Button { model.cancelRender(item) } label: {
                    Label("Cancel", systemImage: "stop.fill").frame(maxWidth: .infinity)
                }
                .buttonStyle(MonochromeButtonStyle())
                .keyboardShortcut(".", modifiers: .command)
                .focusable(false)
            } else {
                Button { model.startRender(item) } label: {
                    Label(model.hasActiveRenders ? "Queue Render" : "Render", systemImage: "film.stack.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(MonochromeButtonStyle(fill: .frameboxViolet))
                .disabled(item.info == nil || model.modelState != .ready)
                .keyboardShortcut("r", modifiers: .command)
                .help(model.modelState == .ready ? "Render this video with these settings (⌘R)" : "Waiting for the model to load")
                .focusable(false)
            }
        }
    }

    private func chooseOutput() {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = item.plannedOutputURL.lastPathComponent
        panel.directoryURL = item.plannedOutputURL.deletingLastPathComponent()
        panel.allowedContentTypes = [item.settings.container == .mov ? .quickTimeMovie : .mpeg4Movie]
        if panel.runModal() == .OK, let url = panel.url {
            item.settings.customOutput = url
            item.settings.outputLocation = .custom
        }
    }

    private func row(_ label: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            rowLabel(label)
            Text(value).monospacedDigit().lineLimit(2)
        }
    }

    private func rowLabel(_ s: String) -> some View {
        Text(s).foregroundStyle(.secondary).frame(width: 72, alignment: .leading)
    }
}

private extension View {
    func settingsFont() -> some View { font(.caption) }
}
