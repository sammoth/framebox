// Shared styling, adapted from Scale n Crop: black chrome, monochrome controls, one accent colour.

import AppKit
import SwiftUI

extension Color {
    /// Accent for primary actions (render) and progress.
    static let frameboxViolet = Color(red: 0.545, green: 0.361, blue: 0.965)   // #8B5CF6
    static let panelStroke = Color.white.opacity(0.12)
}

struct MonochromeButtonStyle: ButtonStyle {
    var prominent = false
    /// A solid fill with white text, overriding `prominent`.
    var fill: Color?

    func makeBody(configuration: Configuration) -> some View {
        MonochromeButton(configuration: configuration, prominent: prominent, fill: fill)
    }

    private struct MonochromeButton: View {
        @Environment(\.isEnabled) private var isEnabled
        let configuration: Configuration
        let prominent: Bool
        let fill: Color?

        var body: some View {
            configuration.label
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .foregroundStyle(fill == nil && prominent ? Color.black : Color.white)
                .background(fill ?? (prominent ? Color.white : Color.black), in: RoundedRectangle(cornerRadius: 6))
                .overlay {
                    RoundedRectangle(cornerRadius: 6)
                        .strokeBorder(Color.white.opacity(configuration.isPressed ? 0.65 : 0.32), lineWidth: 1)
                }
                .opacity(isEnabled ? (configuration.isPressed ? 0.72 : 1) : 0.38)
                .contentShape(RoundedRectangle(cornerRadius: 6))
                .focusEffectDisabled()
        }
    }
}

/// A Double slider with the monochrome track used throughout the app; double-click resets it.
struct MonoSlider: NSViewRepresentable {
    @Binding var value: Double
    let range: ClosedRange<Double>
    let resetValue: Double
    var step: Double = 0

    func makeCoordinator() -> Coordinator { Coordinator(parent: self) }

    func makeNSView(context: Context) -> DoubleClickSlider {
        let slider = DoubleClickSlider()
        slider.cell = MonochromeSliderCell()
        slider.target = context.coordinator
        slider.action = #selector(Coordinator.valueChanged(_:))
        slider.isContinuous = true
        slider.focusRingType = .none
        slider.onDoubleClick = { context.coordinator.reset() }
        return slider
    }

    func updateNSView(_ slider: DoubleClickSlider, context: Context) {
        context.coordinator.parent = self
        slider.minValue = range.lowerBound
        slider.maxValue = range.upperBound
        if abs(slider.doubleValue - value) > 1e-9 { slider.doubleValue = value }
    }

    @MainActor
    final class Coordinator: NSObject {
        var parent: MonoSlider
        init(parent: MonoSlider) { self.parent = parent }

        @objc func valueChanged(_ sender: NSSlider) {
            var v = sender.doubleValue
            if parent.step > 0 { v = (v / parent.step).rounded() * parent.step }
            if v != parent.value { parent.value = v }
        }

        func reset() { parent.value = parent.resetValue }
    }
}

final class DoubleClickSlider: NSSlider {
    var onDoubleClick: (() -> Void)?
    override func mouseDown(with event: NSEvent) {
        if event.clickCount == 2 { onDoubleClick?(); return }
        super.mouseDown(with: event)
    }
}

private final class MonochromeSliderCell: NSSliderCell {
    override func drawBar(inside rect: NSRect, flipped: Bool) {
        let track = NSRect(x: rect.minX, y: rect.midY - 2, width: rect.width, height: 4)
        NSColor(white: 0.18, alpha: 1).setFill()
        NSBezierPath(roundedRect: track, xRadius: 2, yRadius: 2).fill()
        let range = maxValue - minValue
        let fraction = range > 0 ? (doubleValue - minValue) / range : 0
        let filled = NSRect(x: track.minX, y: track.minY, width: track.width * min(max(fraction, 0), 1), height: track.height)
        NSColor(white: 0.55, alpha: 1).setFill()
        NSBezierPath(roundedRect: filled, xRadius: 2, yRadius: 2).fill()
    }
}

/// Small uppercase section heading for the settings pane.
struct SectionHeader: View {
    let title: String
    var body: some View {
        Text(title.uppercased())
            .font(.caption2.weight(.semibold))
            .tracking(0.6)
            .foregroundStyle(.secondary)
    }
}

/// Compact number field in the app's style.
struct NumberField: View {
    let placeholder: String
    @Binding var value: Double
    var format: FloatingPointFormatStyle<Double> = .number.precision(.fractionLength(0 ... 3))
    var width: CGFloat = 56

    var body: some View {
        TextField(placeholder, value: $value, format: format)
            .textFieldStyle(.plain)
            .multilineTextAlignment(.trailing)
            .font(.callout.monospacedDigit())
            .frame(width: width)
            .padding(.horizontal, 6)
            .padding(.vertical, 4)
            .background(Color.black, in: RoundedRectangle(cornerRadius: 5))
            .overlay { RoundedRectangle(cornerRadius: 5).strokeBorder(Color.white.opacity(0.25)) }
    }
}

struct WindowAppearanceConfigurator: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView { WindowAppearanceView() }
    func updateNSView(_ view: NSView, context: Context) {}
}

private final class WindowAppearanceView: NSView {
    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        guard let window else { return }
        window.backgroundColor = .black
        window.isOpaque = true
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.titlebarSeparatorStyle = .none
        window.styleMask.insert(.fullSizeContentView)
        if window.titlebarAccessoryViewControllers.isEmpty {
            // the render queue button, at the right of the titlebar
            let accessory = NSTitlebarAccessoryViewController()
            let host = NSHostingView(rootView: QueueButton(model: AppModel.shared))
            host.frame = NSRect(x: 0, y: 0, width: 44, height: 28)
            accessory.view = host
            accessory.layoutAttribute = .trailing
            window.addTitlebarAccessoryViewController(accessory)
        }
        if ProcessInfo.processInfo.environment["FRAMEBOX_INVISIBLE"] != nil {
            // test hook: a fully transparent, click-through window that never shows on the user's screen;
            // test snapshots render the window's views directly (TestHooks "snap:")
            window.alphaValue = 0
            window.ignoresMouseEvents = true
            window.setFrameAutosaveName("")
        }
        // Since the macOS 27 SDK, SwiftUI's hosting view is stacked above the titlebar container and
        // hides the traffic lights; restore the order. Closing the only window quits, so route the
        // close button through termination (which asks before abandoning a render).
        DispatchQueue.main.async { [weak self, weak window] in
            guard let closeButton = window?.standardWindowButton(.closeButton) else { return }
            closeButton.target = self
            closeButton.action = #selector(WindowAppearanceView.closeButtonClicked)
            guard let titlebarContainer = closeButton.superview?.superview,
                  let frameView = titlebarContainer.superview else { return }
            frameView.addSubview(titlebarContainer, positioned: .above, relativeTo: nil)
        }
    }

    @objc private func closeButtonClicked() { NSApp.terminate(nil) }
}

/// 1st, 2nd, 3rd, 4th… 11th, 12th, 13th… 21st…
func ordinal(_ n: Int) -> String {
    let suffix = (11 ... 13).contains(n % 100) ? "th" : ["th", "st", "nd", "rd", "th", "th", "th", "th", "th", "th"][n % 10]
    return "\(n)\(suffix)"
}

func formatDuration(_ s: Double) -> String {
    guard s.isFinite, s >= 0 else { return "–" }
    if s < 60 { return String(format: "%.2f s", s) }
    let m = Int(s) / 60, sec = s - Double(m * 60)
    return String(format: "%d:%05.2f", m, sec)
}

func formatClock(_ s: Double) -> String {
    guard s.isFinite, s >= 0 else { return "--:--" }
    let total = Int(s)
    return total >= 3600 ? String(format: "%d:%02d:%02d", total / 3600, total / 60 % 60, total % 60)
        : String(format: "%d:%02d", total / 60, total % 60)
}

func formatTimecode(_ s: Double) -> String {
    guard s.isFinite, s >= 0 else { return "–" }
    let m = Int(s) / 60
    return String(format: "%d:%06.3f", m, s - Double(m * 60))
}

func formatBytes(_ b: Double) -> String {
    b >= 1e9 ? String(format: "%.1f GB", b / 1e9) : String(format: "%.0f MB", b / 1e6)
}
