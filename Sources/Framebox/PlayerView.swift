// Main pane: the video view (source preview, live render, finished output, or a generated preview
// frame) with a floating timeline bar underneath.

import AppKit
import GIMM
import SwiftUI

struct PlayerView: View {
    let model: AppModel
    let item: VideoItem
    private static let barHeight: CGFloat = 84

    var body: some View {
        ZStack {
            Color.black
            VideoSurfaceView(surface: item.surface)
                .padding(EdgeInsets(top: 52, leading: 24, bottom: Self.barHeight + 28, trailing: 24))
                .opacity(item.hasFrame ? 1 : 0)
            if let e = item.loadError {
                Label(e, systemImage: "exclamationmark.triangle").foregroundStyle(.secondary).frame(maxWidth: 420)
            } else if !item.hasFrame {
                ProgressView().controlSize(.small)
            }
        }
        .overlay(alignment: .top) { topBar }
        .overlay(alignment: .bottom) { TimelineBar(model: model, item: item).frame(height: Self.barHeight - 16) }
    }

    /// With a caption, badge + caption sit left-aligned in a fixed-width box centred over the video,
    /// so the badge doesn't jump around as the caption's length changes (e.g. while rendering).
    private var topBar: some View {
        HStack(spacing: 8) {
            badge
            if let c = item.caption {
                Text(c).font(.caption.monospacedDigit()).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
            }
        }
        .frame(maxWidth: item.caption == nil ? nil : 760, alignment: .leading)
        .frame(height: 30)
        .padding(.top, 12)
        .padding(.horizontal, 16)
    }

    @ViewBuilder private var badge: some View {
        let (text, filled): (String, Bool) = switch item.viewMode {
        case .source where item.showingEnhanced: ("SOURCE · ENHANCED", true)
        case .source: (item.settings.slowdown > 1.0001 ? "SOURCE · \(OutputSettings.number(item.settings.slowdown))× SLOW, NOT INTERPOLATED" : "SOURCE", false)
        case .live: ("RENDERING", true)
        case .output: ("OUTPUT", true)
        case .frame: (item.showingEnhanced ? "INTERPOLATED FRAME · ENHANCED" : "INTERPOLATED FRAME", true)
        }
        Text(text)
            .font(.caption2.weight(.semibold))
            .tracking(0.5)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(filled ? Color.frameboxViolet : Color.black, in: RoundedRectangle(cornerRadius: 4))
            .overlay { RoundedRectangle(cornerRadius: 4).strokeBorder(Color.white.opacity(filled ? 0 : 0.3)) }
    }
}

// MARK: - Timeline

private struct TimelineBar: View {
    let model: AppModel
    let item: VideoItem
    @AppStorage(VideoItem.loopDefaultsKey) private var loop = false

    var body: some View {
        let S = max(item.settings.slowdown, 1)
        HStack(spacing: 12) {
            Button(action: item.togglePlay) {
                Image(systemName: item.isPlaying ? "pause.fill" : "play.fill").frame(width: 14)
            }
            .buttonStyle(MonochromeButtonStyle())
            .keyboardShortcut(.space, modifiers: [])
            .disabled(item.info == nil || item.viewMode == .live)
            .help("Play / pause (Space)")
            .focusable(false)

            HStack(spacing: 4) {
                Button { item.step(by: -1) } label: { Image(systemName: "backward.frame.fill").frame(width: 14) }
                    .keyboardShortcut(.leftArrow, modifiers: [])
                    .help("Previous frame (←)")
                Button { item.step(by: 1) } label: { Image(systemName: "forward.frame.fill").frame(width: 14) }
                    .keyboardShortcut(.rightArrow, modifiers: [])
                    .help("Next frame (→)")
            }
            .buttonStyle(MonochromeButtonStyle())
            .disabled(item.info == nil || item.viewMode == .live)
            .focusable(false)

            Button { loop.toggle() } label: {
                Image(systemName: "repeat").frame(width: 14)
            }
            .buttonStyle(MonochromeButtonStyle(fill: loop ? .frameboxViolet : nil))
            .help(loop ? "Looping playback: on" : "Loop playback")
            .focusable(false)

            VStack(alignment: .leading, spacing: 1) {
                Text(formatTimecode(item.viewMode == .output ? item.playhead * S : item.playhead))
                Text(item.viewMode == .output ? "src \(formatTimecode(item.playhead))"
                     : S > 1.0001 ? "out \(formatTimecode(item.playhead * S))" : " ")
                    .foregroundStyle(.secondary)
            }
            .font(.caption.monospacedDigit())
            .frame(width: 76, alignment: .leading)

            Scrubber(item: item)
                .frame(height: 44)

            Text(formatClock(item.viewMode == .output ? item.duration * S : item.duration))
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)

            if item.hasOutput {
                Picker("", selection: Binding(get: { item.viewMode == .output ? 1 : 0 },
                                              set: { item.setViewMode($0 == 1 ? .output : .source) })) {
                    Text("Source").tag(0)
                    Text("Output").tag(1)
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 130)
                .disabled(item.renderState.isActive)
                .help("Compare the source with the rendered output")
            }

            let enhanceOn = item.info.map { item.settings.enhance(width: $0.width, height: $0.height).isActive } ?? false
            Button { item.enhancePreview.toggle() } label: {
                Image(systemName: "camera.filters").frame(width: 14)
            }
            .buttonStyle(MonochromeButtonStyle(fill: item.enhancePreview && enhanceOn ? .frameboxViolet : nil))
            .disabled(!enhanceOn || item.renderState.isActive)
            .help(!enhanceOn ? "Enhance preview: turn on denoise or upscale (Enhance settings) first"
                  : item.enhancePreview ? "Enhance preview on: paused frames (source or generated) are shown enhanced. Click to compare with the original (⌘E)"
                  : "Show paused frames (source or generated) denoised/upscaled with the Enhance settings (⌘E)")
            .keyboardShortcut("e")
            .focusable(false)

            Button {
                model.previewFrame(item)
            } label: {
                if item.isGeneratingFrame { ProgressView().controlSize(.mini).frame(width: 14) }
                else { Image(systemName: "wand.and.sparkles").frame(width: 14) }
            }
            .buttonStyle(MonochromeButtonStyle(fill: item.viewMode == .frame ? .frameboxViolet : nil))
            .disabled(item.info == nil || model.hasActiveRenders || model.modelState != .ready || item.isGeneratingFrame)
            .help("Generate the interpolated frame nearest the playhead with these settings (⌘I), enhanced if the enhance preview is on. Moving the playhead discards it")
            .keyboardShortcut("i")
            .focusable(false)
        }
        .padding(.horizontal, 14)
        .background(Color.black.opacity(0.82), in: RoundedRectangle(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(Color.white.opacity(0.18)) }
        .frame(maxWidth: 1000)
        .padding(.horizontal, 16)
        .padding(.bottom, 12)
    }
}

/// Filmstrip with a draggable playhead; shades the part of the source already rendered.
private struct Scrubber: View {
    let item: VideoItem

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width, h = geo.size.height
            let dur = max(item.duration, 1e-6)
            ZStack(alignment: .leading) {
                HStack(spacing: 0) {
                    // fixed slots, so each thumbnail sits at its own time from the moment it loads
                    ForEach(0 ..< item.filmstrip.count, id: \.self) { i in
                        Group {
                            if let img = item.filmstrip[i] {
                                Image(decorative: img, scale: 1)
                                    .resizable()
                                    .interpolation(.medium)
                                    .scaledToFill()
                                    .transition(.opacity)
                            } else {
                                Color.white.opacity(0.04)
                            }
                        }
                        .frame(width: w / CGFloat(max(item.filmstrip.count, 1)), height: h)
                        .clipped()
                    }
                }
                .animation(.easeOut(duration: 0.2), value: item.filmstrip.compactMap { $0 }.count)
                .frame(width: w, height: h, alignment: .leading)
                .background(Color.white.opacity(0.06))
                .opacity(0.75)

                if case .rendering(let s) = item.renderState {
                    Rectangle()
                        .fill(Color.frameboxViolet.opacity(0.35))
                        .frame(width: w * CGFloat(min(s.sourceTime / dur, 1)), height: h)
                    Rectangle()
                        .fill(Color.frameboxViolet)
                        .frame(width: w * CGFloat(min(s.sourceTime / dur, 1)), height: 3)
                        .frame(maxHeight: .infinity, alignment: .bottom)
                }

                Rectangle()
                    .fill(Color.white)
                    .frame(width: 2, height: h + 6)
                    .shadow(color: .black, radius: 1)
                    .offset(x: max(0, min(w - 2, w * CGFloat(item.playhead / dur) - 1)))
            }
            .clipShape(RoundedRectangle(cornerRadius: 5))
            .overlay { RoundedRectangle(cornerRadius: 5).strokeBorder(Color.white.opacity(0.18)) }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { g in
                        item.isScrubbing = true
                        item.scrub(to: Double(min(max(g.location.x / w, 0), 1)) * dur)
                    }
                    .onEnded { _ in item.isScrubbing = false }
            )
            .help(item.viewMode == .live ? "Rendering: the playhead follows the render" : "Drag to scrub")
        }
    }
}
