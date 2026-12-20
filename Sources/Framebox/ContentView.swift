// Window layout: video list | preview + timeline | settings. Modelled on Scale n Crop.

import AppKit
import GIMM
import SwiftUI

struct ContentView: View {
    @State private var model = AppModel.shared
    @State private var openedFiles = OpenedFiles.shared

    var body: some View {
        HStack(spacing: 0) {
            Sidebar(model: model)
                .frame(width: 208)
            divider
            ZStack {
                Color.black
                if let item = model.selected {
                    PlayerView(model: model, item: item)
                } else {
                    emptyState
                }
            }
            if let item = model.selected {
                divider
                SettingsPane(model: model, item: item)
                    .frame(width: 304)   // 272 pt column: fits the widest segmented picker (Scene cut, disabled)
            }
        }
        .foregroundStyle(.white)
        .background(Color.black)
        .background { WindowAppearanceConfigurator() }
        .tint(.frameboxViolet)
        .dropDestination(for: URL.self) { urls, _ in
            model.open(urls)
            return true
        }
        .onChange(of: openedFiles.pending, initial: true) { _, urls in
            guard !urls.isEmpty else { return }
            openedFiles.pending.removeAll()
            model.open(urls)
        }
    }

    private var divider: some View {
        Rectangle().fill(Color.white.opacity(0.1)).frame(width: 1)
    }

    private var emptyState: some View {
        VStack(spacing: 14) {
            Image(systemName: "film.stack")
                .font(.system(size: 44, weight: .light))
                .foregroundStyle(.secondary)
            Button("Open Videos…", systemImage: "plus.rectangle.on.rectangle", action: model.showOpenPanel)
                .buttonStyle(MonochromeButtonStyle())
                .focusable(false)
            Text("or drop videos here")
                .font(.caption)
                .foregroundStyle(.secondary)
            if case .failed(let msg) = model.modelState {
                Text(msg).font(.caption).foregroundStyle(.red).frame(maxWidth: 360)
            }
        }
    }
}

// MARK: - Sidebar

private struct Sidebar: View {
    let model: AppModel
    @FocusState private var focused: Bool

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(model.items.count == 1 ? "1 video" : "\(model.items.count) videos")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Button(action: model.showOpenPanel) { Image(systemName: "plus") }
                    .buttonStyle(MonochromeButtonStyle())
                    .help("Open videos")
                    .focusable(false)
            }
            .padding(.horizontal, 12)
            .padding(.top, 34)
            .padding(.bottom, 8)

            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(spacing: 8) {
                        ForEach(model.items) { item in
                            VideoCell(item: item, isSelected: item.id == model.selectedID, queuePosition: model.queuePosition(of: item))
                                .id(item.id)
                                .onTapGesture {
                                    model.selectedID = item.id
                                    focused = true
                                }
                                .contextMenu { ItemMenu(model: model, item: item) }
                        }
                    }
                    .padding(.horizontal, 12)
                    .padding(.bottom, 12)
                }
                .scrollIndicators(.never)
                .focusable()
                .focused($focused)
                .focusEffectDisabled()
                .onKeyPress(.upArrow) { model.selectPrevious(); return .handled }
                .onKeyPress(.downArrow) { model.selectNext(); return .handled }
                .onChange(of: model.selectedID) { _, id in
                    guard let id else { return }
                    withAnimation(.easeOut(duration: 0.15)) { proxy.scrollTo(id) }
                }
            }

            ModelStatus(state: model.modelState)
                .padding(12)
        }
        .background(Color.black)
    }
}

private struct ModelStatus: View {
    let state: AppModel.ModelState
    var body: some View {
        HStack(spacing: 6) {
            switch state {
            case .loading:
                ProgressView().controlSize(.mini)
                Text("Loading GIMM-VFI…")
            case .ready:
                Circle().fill(Color.frameboxViolet).frame(width: 6, height: 6)
                Text("GIMM-VFI ready")
            case .failed:
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.yellow)
                Text("Model failed to load")
            }
            Spacer()
        }
        .font(.caption2)
        .foregroundStyle(.secondary)
    }
}

private struct VideoCell: View {
    let item: VideoItem
    let isSelected: Bool
    /// Place among the renders waiting to start (1 = next), if this one is waiting.
    let queuePosition: Int?

    var body: some View {
        VStack(spacing: 6) {
            Group {
                if let thumb = item.thumbnail {
                    Image(decorative: thumb, scale: 1).resizable().interpolation(.high).scaledToFit()
                        .overlay(alignment: .bottomTrailing) {
                            if item.info != nil {
                                Text(formatClock(item.duration))
                                    .font(.caption2.monospacedDigit().weight(.medium))
                                    .foregroundStyle(.white)
                                    .padding(.horizontal, 4)
                                    .padding(.vertical, 1)
                                    .background(.black.opacity(0.65), in: RoundedRectangle(cornerRadius: 3))
                                    .padding(4)
                            }
                        }
                } else if item.loadError != nil {
                    Image(systemName: "exclamationmark.triangle").font(.title2).foregroundStyle(.secondary)
                } else {
                    ProgressView().controlSize(.small)
                }
            }
            .frame(maxWidth: .infinity)
            .frame(height: 104)

            Text(item.name)
                .font(.caption)
                .lineLimit(1)
                .truncationMode(.middle)
            Text(sourceDescription)
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
                .lineLimit(1)
            status
        }
        .padding(8)
        .background(Color.white.opacity(isSelected ? 0.1 : 0), in: RoundedRectangle(cornerRadius: 8))
        .overlay {
            RoundedRectangle(cornerRadius: 8)
                .strokeBorder(Color.white.opacity(isSelected ? 0.6 : 0.12), lineWidth: 1)
        }
        .contentShape(RoundedRectangle(cornerRadius: 8))
    }

    private var sourceDescription: String {
        if let e = item.loadError { return e }
        guard let i = item.info else { return "Reading…" }
        return "\(i.width)×\(i.height) · \(OutputSettings.number(i.frameRate)) fps\(i.isVFR ? " VFR" : "")"
    }

    @ViewBuilder private var status: some View {
        switch item.renderState {
        case .idle:
            Text(plannedDescription)
                .font(.caption2.monospacedDigit())
                .foregroundStyle(Color.frameboxViolet.opacity(0.9))
                .lineLimit(1)
        case .queued:
            if let queuePosition {
                Label("Queued · \(ordinal(queuePosition))", systemImage: "clock").font(.caption2).foregroundStyle(.secondary)
            } else {
                Label("Starting…", systemImage: "hourglass").font(.caption2).foregroundStyle(.secondary)
            }
        case .rendering(let s):
            ProgressView(value: s.fraction)
                .progressViewStyle(.linear)
                .tint(.frameboxViolet)
                .controlSize(.small)
        case .finished:
            Label("Rendered", systemImage: "checkmark.circle.fill").font(.caption2).foregroundStyle(Color.frameboxViolet)
        case .cancelled:
            Label("Cancelled (partial)", systemImage: "xmark.circle").font(.caption2).foregroundStyle(.secondary)
        case .failed:
            Label("Failed", systemImage: "exclamationmark.triangle.fill").font(.caption2).foregroundStyle(.yellow)
        }
    }

    private var plannedDescription: String {
        guard let sched = item.schedule else { return " " }
        let s = item.settings.slowdown
        return "→ \(sched.outputIsVFR ? "≈" : "")\(OutputSettings.number(sched.outputFrameRate)) fps" + (s > 1.0001 ? " · \(OutputSettings.number(s))× slow" : "")
    }
}

struct ItemMenu: View {
    let model: AppModel
    let item: VideoItem

    var body: some View {
        Button("Render") { model.startRender(item) }
            .disabled(item.info == nil || item.renderState.isActive || model.modelState != .ready)
        Button("Cancel Render") { model.cancelRender(item) }
            .disabled(!item.renderState.isActive)
        Divider()
        Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([item.url]) }
        if item.hasOutput, let out = item.outputURL {
            Button("Show Output in Finder") { NSWorkspace.shared.activateFileViewerSelecting([out]) }
        }
        Divider()
        Button("Close") { model.close(item) }
    }
}
