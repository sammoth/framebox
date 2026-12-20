// Titlebar button for the render queue: a badge with the number of renders waiting, and a popover
// listing the running render and the waiting ones in the order they will run.

import AppKit
import GIMM
import SwiftUI

struct QueueButton: View {
    let model: AppModel
    @State private var showing = false

    var body: some View {
        let waiting = model.waitingRenders.count
        Button { showing.toggle() } label: {
            Image(systemName: "list.number")
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(model.hasActiveRenders ? .white : .secondary)
                .frame(width: 28, height: 22)
                .overlay(alignment: .topTrailing) {
                    if waiting > 0 {
                        Text("\(waiting)")
                            .font(.system(size: 9, weight: .bold).monospacedDigit())
                            .foregroundStyle(.white)
                            .padding(.horizontal, 3)
                            .frame(minWidth: 14, minHeight: 14)
                            .background(Color.frameboxViolet, in: Capsule())
                            .offset(x: 4, y: -3)
                    }
                }
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusable(false)
        .help(waiting == 0 ? "Render queue" : "Render queue: \(waiting) waiting")
        .popover(isPresented: $showing, arrowEdge: .bottom) {
            QueuePopover(model: model)
        }
    }
}

private struct QueuePopover: View {
    let model: AppModel

    var body: some View {
        let queue = model.renderQueue
        let waiting = queue.filter(\.isWaitingToRender)
        let running = queue.filter { !$0.isWaitingToRender }
        VStack(alignment: .leading, spacing: 10) {
            SectionHeader(title: "Render Queue")
            if queue.isEmpty {
                Text("Nothing queued. Renders you queue run one at a time, in the order you queue them.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            ForEach(running) { item in
                QueueRow(model: model, item: item, position: nil)
            }
            ForEach(Array(waiting.enumerated()), id: \.element.id) { i, item in
                QueueRow(model: model, item: item, position: i + 1)
            }
        }
        .padding(14)
        .frame(width: 300)
        .tint(.frameboxViolet)
    }
}

private struct QueueRow: View {
    let model: AppModel
    let item: VideoItem
    /// Place among the waiting renders (1 = next); nil for the running render.
    let position: Int?

    var body: some View {
        HStack(spacing: 8) {
            Text(position.map { "\($0)." } ?? "")
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .frame(width: 18, alignment: .trailing)
            Group {
                if let thumb = item.thumbnail {
                    Image(decorative: thumb, scale: 1).resizable().interpolation(.high).scaledToFill()
                } else {
                    Color.white.opacity(0.1)
                }
            }
            .frame(width: 44, height: 26)
            .clipShape(RoundedRectangle(cornerRadius: 3))
            VStack(alignment: .leading, spacing: 3) {
                Text(item.name)
                    .font(.caption)
                    .lineLimit(1)
                    .truncationMode(.middle)
                detail
            }
            Spacer(minLength: 4)
            Button { model.cancelRender(item) } label: {
                Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .focusable(false)
            .help(position == nil ? "Cancel this render (the part rendered so far is kept)" : "Remove from the queue")
        }
        .contentShape(Rectangle())
        .onTapGesture { model.selectedID = item.id }
    }

    @ViewBuilder private var detail: some View {
        switch item.renderState {
        case .rendering(let s):
            HStack(spacing: 6) {
                ProgressView(value: s.fraction)
                    .progressViewStyle(.linear)
                    .controlSize(.small)
                Text("\(Int((s.fraction * 100).rounded()))%")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        default:
            Text(position == nil ? (item.renderStage ?? "Starting…") : "Waiting · \(formatClock(item.duration)) long")
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.tail)
        }
    }
}
